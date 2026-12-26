using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq.Expressions;
using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;

namespace SpireHost.Driver;

/// <summary>
/// Runtime-bound compatibility shims across STS2 v0.114.0 and v0.115.0 APIs.
/// Resolves once via compiled Expression delegates so the exact same SpireLens.dll
/// compiles and executes cleanly on both v0.114.0 and v0.115.0 with zero hot-loop reflection.
/// </summary>
public static class Sts2VersionCompat
{
    private delegate List<DamageResult> DamagePreviewFn(
        IRunState runState,
        ICombatState? combatState,
        Creature target,
        decimal damage,
        ValueProp props,
        Creature? dealer,
        CardModel? cardSource);

    private static readonly DamagePreviewFn _damagePreview = BindDamagePreview();
    private static readonly Func<Player, bool> _hasWah = BindMelodyCheck("HasWahMelody", CardTag.Wah);
    private static readonly Func<Player, bool> _hasCho = BindMelodyCheck("HasChoMelody", CardTag.Cho);
    private static readonly Func<Player, bool> _hasKi = BindMelodyCheck("HasKiMelody", CardTag.Ki);
    private static readonly Func<ConductorsBaton, bool> _batonArmed = BindConductorsBatonArmed();

    public static List<DamageResult> GetDamageResultsPreview(
        IRunState runState,
        ICombatState? combatState,
        Creature target,
        decimal damage,
        ValueProp props,
        Creature? dealer,
        CardModel? cardSource)
        => _damagePreview(runState, combatState, target, damage, props, dealer, cardSource);

    public static bool HasWahThisTurn(Player player) => _hasWah(player);
    public static bool HasChoThisTurn(Player player) => _hasCho(player);
    public static bool HasKiThisTurn(Player player) => _hasKi(player);

    public static bool IsConductorsBatonArmed(ConductorsBaton baton) => _batonArmed(baton);

    private static DamagePreviewFn BindDamagePreview()
    {
        MethodInfo? m7 = null;
        MethodInfo? m8 = null;
        foreach (MethodInfo m in typeof(CreatureCmd).GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static))
        {
            if (!string.Equals(m.Name, "GetDamageResultsPreview", StringComparison.Ordinal))
                continue;
            int n = m.GetParameters().Length;
            if (n == 7) m7 = m;
            else if (n == 8) m8 = m;
        }

        ParameterExpression pRun = Expression.Parameter(typeof(IRunState), "runState");
        ParameterExpression pCs = Expression.Parameter(typeof(ICombatState), "combatState");
        ParameterExpression pTgt = Expression.Parameter(typeof(Creature), "target");
        ParameterExpression pDmg = Expression.Parameter(typeof(decimal), "damage");
        ParameterExpression pProps = Expression.Parameter(typeof(ValueProp), "props");
        ParameterExpression pDlr = Expression.Parameter(typeof(Creature), "dealer");
        ParameterExpression pCard = Expression.Parameter(typeof(CardModel), "cardSource");

        if (m8 != null)
        {
            Type timingType = m8.GetParameters()[7].ParameterType;
            object timingVal;
            try { timingVal = Enum.Parse(timingType, "Immediate"); }
            catch { timingVal = Enum.ToObject(timingType, 1); }
            MethodCallExpression call8 = Expression.Call(
                m8, pRun, pCs, pTgt, pDmg, pProps, pDlr, pCard, Expression.Constant(timingVal, timingType));
            return Expression.Lambda<DamagePreviewFn>(call8, pRun, pCs, pTgt, pDmg, pProps, pDlr, pCard).Compile();
        }
        if (m7 != null)
        {
            MethodCallExpression call7 = Expression.Call(m7, pRun, pCs, pTgt, pDmg, pProps, pDlr, pCard);
            return Expression.Lambda<DamagePreviewFn>(call7, pRun, pCs, pTgt, pDmg, pProps, pDlr, pCard).Compile();
        }
        return static (_, _, _, _, _, _, _) => new List<DamageResult>();
    }

    private static Func<Player, bool> BindMelodyCheck(string v115MethodName, CardTag tag)
    {
        BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static;
        ParameterExpression pPlayer = Expression.Parameter(typeof(Player), "player");

        // v0.115.0+: MelodyCmd.HasWahMelody(Player) / HasChoMelody(Player) / HasKiMelody(Player)
        MethodInfo? m115 = typeof(MelodyCmd).GetMethod(v115MethodName, flags, null, new[] { typeof(Player) }, null);
        if (m115 != null && m115.ReturnType == typeof(bool))
        {
            return Expression.Lambda<Func<Player, bool>>(Expression.Call(m115, pPlayer), pPlayer).Compile();
        }

        // Fallback (v0.115.0 generic or v0.114.0): HasMelody(Player, CardTag) or PlayedThisTurn(Player, CardTag)
        foreach (string name in new[] { "HasMelody", "PlayedThisTurn" })
        {
            MethodInfo? m2 = typeof(MelodyCmd).GetMethod(name, flags, null, new[] { typeof(Player), typeof(CardTag) }, null);
            if (m2 != null && m2.ReturnType == typeof(bool))
            {
                return Expression.Lambda<Func<Player, bool>>(
                    Expression.Call(m2, pPlayer, Expression.Constant(tag, typeof(CardTag))), pPlayer).Compile();
            }
        }
        return static _ => false;
    }

    private static Func<ConductorsBaton, bool> BindConductorsBatonArmed()
    {
        BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;
        FieldInfo? f115 = typeof(ConductorsBaton).GetField("_triggeredCompletions", flags);
        if (f115 != null)
        {
            return cb =>
            {
                object? val = f115.GetValue(cb);
                if (val == null) return true;
                if (val is ICollection col) return col.Count == 0;
                PropertyInfo? cntProp = val.GetType().GetProperty("Count");
                if (cntProp?.GetValue(val) is int cnt) return cnt == 0;
                return false;
            };
        }
        FieldInfo? f114 = typeof(ConductorsBaton).GetField("_triggeredThisTurn", flags);
        if (f114 != null)
        {
            return cb => f114.GetValue(cb) is bool b && !b;
        }
        return static _ => false;
    }
}
