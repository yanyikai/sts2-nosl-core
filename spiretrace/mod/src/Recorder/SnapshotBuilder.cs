using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Powers;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;
using SpireHost.Driver;
using SpireTrace.Advisor;
using SpireTrace.Decisions;
using SpireTrace.Game;

namespace SpireTrace.Recorder;

/// <summary>
/// Builds strictly public (NoSL-safe) JSON snapshots for runs, decisions, legal actions, combat states,
/// and macro screens. Never reads or exports hidden draw-pile shuffle order, RNG internal state, or enemy
/// internal future move IDs.
/// </summary>
public static class SnapshotBuilder
{
    public const string SchemaVersion = "spiretrace.v1";

    private static readonly FieldInfo? s_numReloadsField =
        typeof(RunManager).GetField("_numReloads", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static readonly FieldInfo? s_startTimeField =
        typeof(RunManager).GetField("_startTime", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static readonly Creature[] s_noCreatures = Array.Empty<Creature>();

    public static int GetNumReloads(RunManager? rm)
    {
        if (rm == null || s_numReloadsField == null) return 0;
        try
        {
            object? val = s_numReloadsField.GetValue(rm);
            return val is int n ? n : 0;
        }
        catch
        {
            return 0;
        }
    }

    public static long GetRunStartTime(RunManager? rm)
    {
        if (rm == null || s_startTimeField == null) return 0;
        try
        {
            object? val = s_startTimeField.GetValue(rm);
            return val is long ts ? ts : 0;
        }
        catch
        {
            return 0;
        }
    }

    public static string SafeSeed(RunState run)
    {
        try
        {
            return run.Rng?.StringSeed ?? "";
        }
        catch
        {
            return "";
        }
    }

    public static string SafeCharacter(Player player)
    {
        try
        {
            return Labels.NormalizeCharacterId(player.Character?.Id?.Entry ?? "UNKNOWN");
        }
        catch
        {
            return "UNKNOWN";
        }
    }

    public static string SafeRoomType(RunState run)
    {
        try
        {
            return run.CurrentRoom?.RoomType.ToString() ?? "None";
        }
        catch
        {
            return "None";
        }
    }

    public static string? SafeEncounterId(CombatState? cs)
    {
        try
        {
            return cs?.Encounter?.Id?.Entry;
        }
        catch
        {
            return null;
        }
    }

    public static JsonObject BuildRunStart(
        string runId,
        string sessionId,
        int episode,
        RunState run,
        Player player,
        FrameSource frames,
        int numReloads,
        long runStartTime)
    {
        ReleaseInfo? rel = ReleaseInfoManager.Instance?.ReleaseInfo;
        JsonArray modsArr = new JsonArray();
        try
        {
            foreach (Mod m in ModManager.Mods)
            {
                if (m.state != ModLoadState.Loaded) continue;
                modsArr.Add(new JsonObject
                {
                    ["id"] = m.manifest?.id ?? "",
                    ["version"] = m.manifest?.version ?? "",
                    ["source"] = m.modSource.ToString(),
                    ["affects_gameplay"] = m.manifest?.affectsGameplay ?? true,
                });
            }
        }
        catch { }

        JsonObject unlockObj = new JsonObject();
        try
        {
            UnlockState? u = run.UnlockState ?? player.UnlockState;
            if (u != null)
            {
                unlockObj["number_of_runs"] = u.NumberOfRuns;
                unlockObj["unlocked_characters"] = u.Characters?.Count() ?? 0;
                unlockObj["unlocked_relics"] = u.Relics?.Count() ?? 0;
                unlockObj["unlocked_potions"] = u.Potions?.Count() ?? 0;
                unlockObj["unlocked_cards"] = u.Cards?.Count() ?? 0;
            }
        }
        catch { }

        return new JsonObject
        {
            ["type"] = "run_start",
            ["schema"] = SchemaVersion,
            ["recorder_version"] = Entry.Version,
            ["recorded_at_utc"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["run_id"] = runId,
            ["session_id"] = sessionId,
            ["episode"] = episode,
            ["game_version"] = rel?.Version ?? "unknown",
            ["game_commit"] = rel?.Commit ?? "",
            ["game_branch"] = rel?.Branch ?? "",
            ["main_assembly_hash"] = rel?.MainAssemblyHash ?? 0,
            ["character"] = SafeCharacter(player),
            ["ascension"] = run.AscensionLevel,
            ["game_mode"] = run.GameMode.ToString(),
            ["is_custom_game"] = run.IsCustomGame,
            ["seed"] = SafeSeed(run),
            ["run_start_time"] = runStartTime,
            ["started_at_act"] = run.CurrentActIndex + 1,
            ["started_at_floor"] = run.TotalFloor,
            ["starting_hp"] = player.Creature?.CurrentHp ?? 0,
            ["starting_max_hp"] = player.Creature?.MaxHp ?? 0,
            ["starting_gold"] = player.Gold,
            ["max_potion_slots"] = player.MaxPotionCount,
            ["num_reloads_at_start"] = numReloads,
            ["encoder_reset_flags"] = frames.EffectiveResetFlags,
            ["vocab_hash"] = $"0x{frames.VocabHash:X8}",
            ["catalog_hash"] = $"0x{unchecked((uint)frames.CatalogHash):X8}",
            ["draw_knowledge_installed"] = DrawKnowledgeTracker.IsFullyInstalled,
            ["unlock_state"] = unlockObj,
            ["loaded_mods"] = modsArr,
        };
    }

    public static JsonArray BuildLegalActions(Decision d, IReadOnlyList<string> labels, RunState run)
    {
        JsonArray arr = new JsonArray();
        CombatState? cs = (CombatManager.Instance.IsInProgress && run.CurrentRoom is CombatRoom cr) ? cr.CombatState : null;
        for (int i = 0; i < d.Actions.Count; i++)
        {
            LegalAction a = d.Actions[i];
            JsonObject obj = new JsonObject
            {
                ["index"] = i,
                ["verb"] = a.Verb.ToString(),
                ["label"] = i < labels.Count ? labels[i] : "",
            };

            switch (a.Source.Object)
            {
                case CardModel card:
                    obj["card_id"] = card.Id?.Entry ?? "";
                    obj["upgrade_level"] = card.CurrentUpgradeLevel;
                    if (card.Enchantment != null)
                    {
                        obj["enchantment"] = card.Enchantment.Id?.Entry ?? "";
                    }
                    obj["cost_x"] = card.EnergyCost.CostsX;
                    if (!card.EnergyCost.CostsX)
                    {
                        try { obj["energy_cost"] = card.EnergyCost.GetWithModifiers(CostModifiers.All); } catch { }
                    }
                    break;

                case MerchantEntry me:
                    obj["shop_price"] = me.IsStocked ? me.Cost : -1;
                    obj["affordable"] = me.EnoughGold;
                    if (me is MerchantCardEntry mce && mce.CreationResult?.Card != null)
                    {
                        obj["card_id"] = mce.CreationResult.Card.Id?.Entry ?? "";
                        obj["upgrade_level"] = mce.CreationResult.Card.CurrentUpgradeLevel;
                        obj["on_sale"] = mce.IsOnSale;
                    }
                    else if (me is MerchantRelicEntry mre && mre.Model != null)
                    {
                        obj["relic_id"] = mre.Model.Id?.Entry ?? "";
                    }
                    else if (me is MerchantPotionEntry mpe && mpe.Model != null)
                    {
                        obj["potion_id"] = mpe.Model.Id?.Entry ?? "";
                    }
                    else if (me is MerchantCardRemovalEntry)
                    {
                        obj["shop_action"] = "CARD_REMOVAL";
                    }
                    break;

                case Reward rw:
                    obj["reward_type"] = rw.RewardType.ToString();
                    if (rw is GoldReward gr) obj["gold_amount"] = gr.Amount;
                    else if (rw is PotionReward pr && pr.Potion != null) obj["potion_id"] = pr.Potion.Id?.Entry ?? "";
                    else if (rw is RelicReward rr && rr.Relic != null) obj["relic_id"] = rr.Relic.Id?.Entry ?? "";
                    break;

                case CardRewardAlternative alt:
                    obj["alt_id"] = alt.OptionId ?? "";
                    break;

                case EventOption evOpt:
                    obj["option_index"] = a.Source.Index;
                    obj["option_key"] = evOpt.TextKey ?? "";
                    break;

                case RestSiteOption restOpt:
                    obj["option_index"] = a.Source.Index;
                    obj["option_id"] = restOpt.OptionId ?? "";
                    break;

                case RelicModel relic:
                    obj["relic_id"] = relic.Id?.Entry ?? "";
                    break;
            }

            if (a.Verb is Verb.UsePotion or Verb.DiscardPotion)
            {
                int slot = a.Source.Index;
                obj["potion_slot"] = slot;
                Player? p = run.Players.Count > 0 ? run.Players[0] : null;
                if (p != null && slot >= 0 && slot < p.PotionSlots.Count && p.PotionSlots[slot] != null)
                {
                    obj["potion_id"] = p.PotionSlots[slot]!.Id?.Entry ?? "";
                }
            }

            if (a.Verb == Verb.Travel)
            {
                int row = a.Source.Index / 64;
                int col = a.Source.Index % 64;
                obj["map_row"] = row;
                obj["map_col"] = col;
            }

            if (!a.Target.IsNone && a.Target.Object is Creature target)
            {
                obj["target_id"] = target.IsPlayer
                    ? (target.Player?.Character?.Id?.Entry ?? "PLAYER")
                    : (target.Monster?.Id?.Entry ?? "ENEMY");
                obj["target_hp"] = target.CurrentHp;
                obj["target_block"] = target.Block;
                if (cs != null)
                {
                    int slot = IndexOfCreature(cs.Enemies, target);
                    if (slot >= 0) obj["target_enemy_slot"] = slot;
                }
            }

            arr.Add(obj);
        }
        return arr;
    }

    public static JsonObject BuildCombatSnapshot(
        RunState run,
        CombatState cs,
        Player player,
        Decision d,
        RunContext? ctx)
    {
        PlayerCombatState? pcs = player.PlayerCombatState;
        Creature pc = player.Creature;

        JsonObject playerObj = new JsonObject
        {
            ["hp"] = pc.CurrentHp,
            ["max_hp"] = pc.MaxHp,
            ["block"] = pc.Block,
            ["energy"] = pcs?.Energy ?? 0,
            ["max_energy"] = pcs?.MaxEnergy ?? player.MaxEnergy,
            ["stars"] = pcs?.Stars ?? 0,
            ["gold"] = player.Gold,
            ["powers"] = BuildPowers(pc),
            ["relics"] = BuildRelics(player),
            ["potions"] = BuildPotions(player),
        };

        if (pcs?.OrbQueue != null && pcs.OrbQueue.Capacity > 0)
        {
            JsonArray orbs = new JsonArray();
            foreach (OrbModel orb in pcs.OrbQueue.Orbs)
            {
                orbs.Add(new JsonObject
                {
                    ["id"] = orb.Id?.Entry ?? "",
                    ["passive"] = (int)orb.PassiveVal,
                    ["evoke"] = (int)orb.EvokeVal,
                });
            }
            playerObj["orb_capacity"] = pcs.OrbQueue.Capacity;
            playerObj["orbs"] = orbs;
        }

        // Hand is ordered as shown to the player.
        JsonArray handArr = new JsonArray();
        if (pcs?.Hand != null)
        {
            foreach (CardModel c in pcs.Hand.Cards)
            {
                handArr.Add(BuildCardBrief(c, includeCost: true));
            }
        }

        // STRICT NoSL: draw_pile_public is canonically sorted — NEVER reveals hidden shuffle order!
        JsonArray drawPublic = new JsonArray();
        int drawCount = 0;
        if (pcs?.DrawPile != null)
        {
            drawCount = pcs.DrawPile.Cards.Count;
            List<CardModel> sorted = pcs.DrawPile.Cards
                .OrderBy(c => c.Id?.Entry ?? "", StringComparer.Ordinal)
                .ThenBy(c => c.CurrentUpgradeLevel)
                .ThenBy(c => c.Enchantment?.Id?.Entry ?? "", StringComparer.Ordinal)
                .ToList();
            foreach (CardModel c in sorted)
            {
                drawPublic.Add(BuildCardBrief(c, includeCost: false));
            }
        }

        // Publicly known top/bottom draw positions (only when DrawKnowledgeTracker is fully installed).
        JsonArray knownTop = new JsonArray();
        JsonArray knownBottom = new JsonArray();
        if (DrawKnowledgeTracker.IsFullyInstalled && ctx != null)
        {
            PlayerDrawKnowledge? dk = ctx.DrawKnowledge.TryGet(player);
            if (dk != null)
            {
                foreach (KnownDrawSlot slot in dk.Top)
                {
                    knownTop.Add(BuildCardBrief(slot.Card, includeCost: false));
                }
                foreach (KnownDrawSlot slot in dk.Bottom)
                {
                    knownBottom.Add(BuildCardBrief(slot.Card, includeCost: false));
                }
            }
        }

        JsonArray discardArr = new JsonArray();
        if (pcs?.DiscardPile != null)
        {
            foreach (CardModel c in pcs.DiscardPile.Cards)
            {
                discardArr.Add(BuildCardBrief(c, includeCost: false));
            }
        }

        JsonArray exhaustArr = new JsonArray();
        if (pcs?.ExhaustPile != null)
        {
            foreach (CardModel c in pcs.ExhaustPile.Cards)
            {
                exhaustArr.Add(BuildCardBrief(c, includeCost: false));
            }
        }

        JsonArray enemiesArr = new JsonArray();
        bool enemyTurn = cs.CurrentSide != CombatSide.Player;
        ulong? savedNetId = LocalContext.NetId;
        try
        {
            LocalContext.NetId = player.NetId;
            IReadOnlyList<Creature> enemies = cs.Enemies;
            for (int i = 0; i < enemies.Count; i++)
            {
                Creature e = enemies[i];
                bool showHp = e.HpDisplay.ShowsNumbers() && e.MaxHp < 9999;
                bool intentPerformed = IntentTracker.IntentPerformed(e);
                bool showIntents = (e.IsAlive || IsRevivingEnemy(e)) && (!enemyTurn || !intentPerformed);
                JsonObject eObj = new JsonObject
                {
                    ["slot"] = i,
                    ["id"] = e.Monster?.Id?.Entry ?? "UNKNOWN",
                    ["hp"] = showHp ? e.CurrentHp : -1,
                    ["max_hp"] = showHp ? e.MaxHp : -1,
                    ["block"] = e.Block,
                    ["alive"] = e.IsAlive,
                    ["intent_performed"] = intentPerformed,
                    ["powers"] = BuildPowers(e),
                    ["intents"] = showIntents ? BuildPublicIntents(e) : new JsonArray(),
                };
                enemiesArr.Add(eObj);
            }
        }
        finally
        {
            LocalContext.NetId = savedNetId;
        }

        JsonObject snap = new JsonObject
        {
            ["encounter_id"] = SafeEncounterId(cs) ?? "",
            ["room_type"] = SafeRoomType(run),
            ["round"] = cs.RoundNumber,
            ["player"] = playerObj,
            ["hand"] = handArr,
            ["draw_pile_count"] = drawCount,
            ["draw_pile_public"] = drawPublic,
            ["known_draw_top"] = knownTop,
            ["known_draw_bottom"] = knownBottom,
            ["discard_pile"] = discardArr,
            ["exhaust_pile"] = exhaustArr,
            ["enemies"] = enemiesArr,
        };

        if (d.Kind == DecisionKind.CardSelect && d.Context is CardSelectContext sel)
        {
            snap["card_select"] = BuildCardSelectContext(sel);
        }

        return snap;
    }

    public static JsonObject BuildMacroSnapshot(RunState run, Player player, Decision d)
    {
        JsonObject snap = new JsonObject
        {
            ["act"] = run.CurrentActIndex + 1,
            ["floor"] = run.TotalFloor,
            ["room_type"] = SafeRoomType(run),
            ["hp"] = player.Creature?.CurrentHp ?? 0,
            ["max_hp"] = player.Creature?.MaxHp ?? 0,
            ["gold"] = player.Gold,
            ["relics"] = BuildRelics(player),
            ["potions"] = BuildPotions(player),
            ["deck_count"] = player.Deck?.Cards?.Count ?? 0,
            ["deck"] = BuildDeckBrief(player),
        };

        if (run.CurrentMapCoord is MapCoord mc)
        {
            snap["map_coord"] = new JsonObject { ["row"] = mc.row, ["col"] = mc.col };
        }

        if (d.Kind == DecisionKind.Shop && d.Context is ShopContext sc)
        {
            JsonArray invArr = new JsonArray();
            MerchantInventory inv = sc.Inventory;
            List<MerchantEntry> entries = inv.AllEntries;
            for (int i = 0; i < entries.Count; i++)
            {
                MerchantEntry e = entries[i];
                if (!e.IsStocked) continue;
                JsonObject item = new JsonObject
                {
                    ["slot"] = i,
                    ["price"] = e.Cost,
                    ["affordable"] = e.EnoughGold,
                };
                switch (e)
                {
                    case MerchantCardEntry ce:
                        item["section"] = inv.ColorlessCardEntries.Contains(ce) ? "COLORLESS_CARD" : "CHARACTER_CARD";
                        item["on_sale"] = ce.IsOnSale;
                        if (ce.CreationResult?.Card != null)
                        {
                            item["card_id"] = ce.CreationResult.Card.Id?.Entry ?? "";
                            item["upgrade_level"] = ce.CreationResult.Card.CurrentUpgradeLevel;
                        }
                        break;
                    case MerchantRelicEntry re:
                        item["section"] = "RELIC";
                        item["relic_id"] = re.Model?.Id?.Entry ?? "";
                        break;
                    case MerchantPotionEntry pe:
                        item["section"] = "POTION";
                        item["potion_id"] = pe.Model?.Id?.Entry ?? "";
                        break;
                    case MerchantCardRemovalEntry:
                        item["section"] = "CARD_REMOVAL";
                        break;
                }
                invArr.Add(item);
            }
            snap["shop_inventory"] = invArr;
            snap["fake_merchant"] = sc.FakeMerchant;
        }
        else if (d.Kind == DecisionKind.CardSelect && d.Context is CardSelectContext sel)
        {
            snap["card_select"] = BuildCardSelectContext(sel);
        }
        else if (d.Kind == DecisionKind.Map && run.Map != null)
        {
            try
            {
                JsonArray pts = new JsonArray();
                foreach (MapPoint pt in run.Map.GetAllMapPoints())
                {
                    JsonArray children = new JsonArray();
                    foreach (MapPoint ch in pt.Children)
                    {
                        children.Add(new JsonObject { ["row"] = ch.coord.row, ["col"] = ch.coord.col });
                    }
                    pts.Add(new JsonObject
                    {
                        ["row"] = pt.coord.row,
                        ["col"] = pt.coord.col,
                        ["type"] = pt.PointType.ToString(),
                        ["children"] = children,
                    });
                }
                snap["act_map"] = pts;
            }
            catch { }
        }

        return snap;
    }

    public static JsonArray BuildPotionList(Player player)
    {
        JsonArray arr = new JsonArray();
        IReadOnlyList<PotionModel?> slots = player.PotionSlots;
        for (int i = 0; i < slots.Count; i++)
        {
            if (slots[i] != null)
            {
                arr.Add(slots[i]!.Id?.Entry ?? "");
            }
        }
        return arr;
    }

    private static JsonObject BuildCardSelectContext(CardSelectContext sel)
    {
        JsonArray picked = new JsonArray();
        foreach (CardModel c in sel.Picked)
        {
            picked.Add(BuildCardBrief(c, includeCost: false));
        }
        return new JsonObject
        {
            ["kind"] = sel.Kind.ToString(),
            ["source_model"] = sel.SourceModel?.Id?.Entry ?? "",
            ["pile"] = sel.Pile?.ToString() ?? "",
            ["min_select"] = sel.MinSelect,
            ["max_select"] = sel.MaxSelect,
            ["can_skip"] = sel.CanSkip,
            ["cancelable"] = sel.Cancelable,
            ["picked_so_far"] = picked,
        };
    }

    private static JsonObject BuildCardBrief(CardModel c, bool includeCost)
    {
        JsonObject o = new JsonObject
        {
            ["id"] = c.Id?.Entry ?? "",
            ["upg"] = c.CurrentUpgradeLevel,
        };
        if (c.Enchantment != null)
        {
            o["enchant"] = c.Enchantment.Id?.Entry ?? "";
        }
        if (includeCost)
        {
            o["cost_x"] = c.EnergyCost.CostsX;
            if (!c.EnergyCost.CostsX)
            {
                try { o["cost"] = c.EnergyCost.GetWithModifiers(CostModifiers.All); } catch { }
            }
        }
        return o;
    }

    private static JsonArray BuildDeckBrief(Player player)
    {
        JsonArray arr = new JsonArray();
        if (player.Deck?.Cards != null)
        {
            foreach (CardModel c in player.Deck.Cards)
            {
                arr.Add(BuildCardBrief(c, includeCost: false));
            }
        }
        return arr;
    }

    private static JsonArray BuildRelics(Player player)
    {
        JsonArray arr = new JsonArray();
        foreach (RelicModel r in player.Relics)
        {
            JsonObject o = new JsonObject { ["id"] = r.Id?.Entry ?? "" };
            if (r.ShowCounter)
            {
                o["counter"] = r.DisplayAmount;
            }
            arr.Add(o);
        }
        return arr;
    }

    private static JsonArray BuildPotions(Player player)
    {
        JsonArray arr = new JsonArray();
        IReadOnlyList<PotionModel?> slots = player.PotionSlots;
        for (int i = 0; i < slots.Count; i++)
        {
            PotionModel? p = slots[i];
            if (p == null) continue;
            arr.Add(new JsonObject
            {
                ["slot"] = i,
                ["id"] = p.Id?.Entry ?? "",
            });
        }
        return arr;
    }

    private static JsonArray BuildPowers(Creature c)
    {
        JsonArray arr = new JsonArray();
        foreach (PowerModel pw in c.Powers)
        {
            if (!pw.IsVisible) continue;
            arr.Add(new JsonObject
            {
                ["id"] = pw.Id?.Entry ?? "",
                ["amount"] = pw.StackType == PowerStackType.Counter ? pw.DisplayAmount : 0,
            });
        }
        return arr;
    }

    private static JsonArray BuildPublicIntents(Creature enemy)
    {
        JsonArray arr = new JsonArray();
        IReadOnlyList<AbstractIntent>? intents = enemy.Monster?.NextMove?.Intents;
        if (intents == null) return arr;
        for (int i = 0; i < intents.Count; i++)
        {
            AbstractIntent it = intents[i];
            JsonObject o = new JsonObject
            {
                ["type"] = it.IntentType.ToString(),
            };
            if (it is AttackIntent atk)
            {
                o["hits"] = atk.Repeats;
                try
                {
                    o["single_damage"] = atk.GetSingleDamage(s_noCreatures, enemy);
                }
                catch { }
            }
            else if (it is StatusIntent st)
            {
                o["card_count"] = st.CardCount;
            }
            arr.Add(o);
        }
        return arr;
    }

    private static bool IsRevivingEnemy(Creature c) =>
        !c.IsAlive && (c.HasPower<AdaptablePower>() || c.HasPower<ReattachPower>() || c.HasPower<IllusionPower>());

    private static int IndexOfCreature(IReadOnlyList<Creature> list, Creature target)
    {
        for (int i = 0; i < list.Count; i++)
        {
            if (ReferenceEquals(list[i], target)) return i;
        }
        return -1;
    }
}
