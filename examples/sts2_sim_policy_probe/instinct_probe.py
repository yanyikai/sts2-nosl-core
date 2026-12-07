"""Drive an iRyougi simulator game with Spire Mentor's seedless Instinct policy."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def card(item, index):
    result = dict(id=item["id"], index=index, name=item["id"], type=item["type"],
                  rarity=item["rarity"], target_type=item["target"], cost=item["cost"],
                  upgraded=item["upgrades"] > 0, upgrade_level=item["upgrades"],
                  keywords=item["keywords"])
    if len(item["enchantments"]) == 1:
        result["enchantment"] = item["enchantments"][0]
    if item.get("forgedBaseDamage") is not None:
        result["stats"] = {"damage": item["forgedBaseDamage"]}
    if item["starCost"] > 0:
        result["star_cost"] = item["starCost"]
    return result


def powers(items):
    return [dict(id=p["id"], name=p["id"].removesuffix("_POWER").replace("_", " ").title(),
                 amount=p["amount"]) for p in items]


def board(frame):
    obs, detail = frame["obs"], frame["detail"]
    player = obs["player"]
    deck = [card(c, i) for i, c in enumerate(detail["deck"])]
    potions = [dict(slot=i, index=i, id=p, entry=p, name=p) for i, p in enumerate(detail["potionSlots"]) if p]
    relics = [dict(id=r["modelId"].removeprefix("RELIC."), name=r["modelId"].removeprefix("RELIC."),
                   counter=r["counter"]) for r in obs["relics"]]
    return dict(player=dict(hp=player["currentHp"], max_hp=player["maxHp"], block=player["block"],
                            gold=player["gold"], potions=potions, potion_slots=player["potionSlots"],
                            relics=relics, deck=deck, powers=powers(detail["playerPowers"])),
                context=dict(act=detail["act"], act_name=detail["actName"], total_floor=detail["floor"],
                             room_type=detail["room"] or "Map"),
                energy=player["energy"], max_energy=detail["maxEnergy"], round=detail["turn"] or 1)


def public_map(frame, boss_ids):
    obs, detail = frame["obs"], frame["detail"]
    nodes = detail["map"]
    bosses = sorted((n for n in nodes if n["type"] == "Boss"), key=lambda n: n["row"])
    m = obs["map"]
    out = dict(nodes=nodes, current=dict(col=m["currentCol"], row=m["currentRow"]),
               visited=[dict(col=n["col"], row=n["row"]) for n in m["nodes"] if n["visited"]])
    for node, key, boss_id in zip(bosses, ("boss", "second_boss"), (detail["boss"], detail["secondBoss"])):
        registry_id = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", boss_id).upper() if boss_id else None
        if registry_id and registry_id not in boss_ids:
            if registry_id + "_BOSS" not in boss_ids:
                raise ValueError(f"Unknown public boss {boss_id}")
            registry_id += "_BOSS"
        out[key] = dict(col=node["col"], row=node["row"], id=registry_id)
    return out


class Probe:
    def __init__(self, args):
        sys.path.insert(0, str(args.source.resolve() / "sts2-pycli/python"))
        sys.path.insert(0, str(args.native.resolve()))
        import headless_eval
        import realgame_instinct
        import sts2_rs
        from bench_agents.instinct_policy import InstinctPolicy
        from sts2_hint.recommender import RecommendConfig
        if hashlib.sha256(args.weights.read_bytes()).hexdigest() != "7a120410a90221e0889a787ece486af4aff3b87907b2fb5b7eade9ad14779a29":
            raise ValueError("Expected the pinned five-character checkpoint")
        realgame_instinct.WEIGHTS_RELPATH = args.weights.resolve()
        self.hero = args.character
        if self.hero == "Fool":
            if not args.fool_weights or hashlib.sha256(args.fool_weights.read_bytes()).hexdigest() != "c8f3f816a0c31ad4536675a9621f5d8de79b28f1858f030865dabee58e70c0ec":
                raise ValueError("Expected the pinned Fool v0.114.0 checkpoint")
            realgame_instinct.FOOL_WEIGHTS_RELPATH = args.fool_weights.resolve()
        self.policy = InstinctPolicy(self.hero, 10, "v0.114.0")
        if {"character": self.hero, "game_version": "v0.114.0"} not in self.policy.adv.capabilities():
            raise ValueError(f"Instinct unavailable for {self.hero}")
        self.policy.new_run()
        self.h = headless_eval
        self.rs = sts2_rs
        self.solo_chest = args.solo_chest
        self.boss_ids = {enc["id"] for enc in sts2_rs.list_encounters() if enc["tier"] == "Boss"}
        self.config = RecommendConfig(character=self.hero, ascension=10, hidden_info="beliefdraw", seed=0)
        self.mirror = headless_eval.CombatMirror(self.config, policy=headless_eval.policy_from_env(),
                                                label="sts2-sim-public")
        self.combat_floor = None
        self.pending = None
        self.pending_picks = None

    def answer(self, message, state, layout):
        answer = self.policy.screen(message, state, layout)
        if answer is None:
            raise ValueError(f"No action for {message['type']}: {self.policy.unavailable}")
        return answer

    def deck_target(self, choices, state, layout, detail, prompt):
        cards = [card(detail["deck"][int(c["label"].split(":")[1])], i)
                 for i, c in enumerate(choices)]
        state.update(decision="card_select", prompt_key=prompt, min_select=1, max_select=1,
                     cancelable=False, cards=cards)
        answer = self.answer(self.h.to_bridge_card_select(state, self.hero), state, layout)
        indices = answer.get("indices", [answer.get("index")])
        if len(indices) != 1 or not isinstance(indices[0], int) or not 0 <= indices[0] < len(choices):
            raise ValueError(f"Unmapped {prompt} decision {answer}")
        return choices[indices[0]]["slotIndex"], "model"

    def rest(self, choices, state, layout, detail):
        options = {}
        for choice in choices:
            key = choice["label"].split(":")[0]
            options.setdefault(key, []).append(choice)
        keys = list(options)
        state.update(decision="rest_site", options=[dict(index=i, option_id=k.upper(), name=k)
                                                   for i,k in enumerate(keys)])
        answer = self.answer(self.h.to_bridge_rest_site(state, self.hero), state, layout)
        idx = answer.get("index")
        if not isinstance(idx, int) or not 0 <= idx < len(keys):
            raise ValueError(f"Unmapped rest action {answer}")
        key = keys[idx]
        if key == "smith":
            return self.deck_target(options[key], state, layout, detail, "TO_UPGRADE")
        if len(options[key]) == 1:
            return options[key][0]["slotIndex"], "model"
        raise ValueError(f"Unsupported rest target {key}")

    def shop(self, choices, state, layout, detail):
        context = detail["context"]
        stock = context["stock"]
        state["decision"] = "shop"
        available = {}
        for plural, kind in (("cards", "buy_card"), ("relics", "buy_relic"), ("potions", "buy_potion")):
            entries = []
            for item in stock[plural]:
                idx = item["index"]
                entry = card(item["card"], idx) if plural == "cards" else dict(id=item["id"], name=item["id"], index=idx)
                entry["cost"] = item["price"]
                entries.append(entry)
                available[(kind, idx)] = item["canBuy"]
            state[plural] = entries
        removal = stock["removal"]
        if not removal["purchased"]:
            state["card_removal_cost"] = removal["price"]
        message, commands = self.h.to_bridge_shop(state, self.hero)
        for option, command in zip(message["options"], commands):
            action = command["action"]
            if action in {"buy_card", "buy_relic", "buy_potion"}:
                idx = command["args"][action.removeprefix("buy_") + "_index"]
                option["enabled"] = available[action, idx]
            elif action == "remove_card":
                option["enabled"] = removal["canBuy"]
        answer = self.answer(message, state, layout)
        idx = answer.get("index")
        if not isinstance(idx, int) or not 0 <= idx < len(commands) or not message["options"][idx]["enabled"]:
            raise ValueError(f"Unmapped shop action {answer}")
        command = commands[idx]
        action = command["action"]
        if action == "remove_card":
            targets = [c for c in choices if c["label"].startswith("remove_card:")]
            return self.deck_target(targets, state, layout, detail, "TO_REMOVE")
        if action == "leave_room":
            return next(c["slotIndex"] for c in choices if c["label"] == "leave"), "model"
        item_index = command["args"][action.removeprefix("buy_") + "_index"]
        key = {"buy_card":"BuyCard", "buy_relic":"BuyRelic", "buy_potion":"BuyPotion"}[action]
        return next(a["slot"] for a in context["actions"] if a["kind"] == key and a["index"] == item_index), "model"

    def combat_board(self, frame, state, playable):
        detail = frame["detail"]
        if self.combat_floor != detail["floor"]:
            self.mirror.drop("new combat")
            self.combat_floor = detail["floor"]
        for key, pile in (("hand", "hand"), ("draw_pile", "draw"), ("discard_pile", "discard"),
                          ("exhaust_pile", "exhaust")):
            state[key] = [card(c, i) for i, c in enumerate(detail[pile] or [])]
        for c in state["hand"]:
            c["can_play"] = c["index"] in playable
        if self.hero == "Regent" or detail["stars"]:
            state["stars"] = detail["stars"]
        if detail.get("orbCapacity"):
            state["orb_slots"] = detail["orbCapacity"]
            state["orbs"] = [dict(type=o["id"].removesuffix("_ORB").title(), passive=o["passive"], evoke=o["evoke"])
                             for o in detail["orbs"]]
        for ally in detail.get("allies") or []:
            if ally["isPet"] and ally["id"] in {"OSTY","WUPPY"}:
                state[ally["id"].lower()] = dict(alive=ally["isAlive"], hp=ally["hp"], max_hp=ally["maxHp"],
                                                 block=ally["block"])
        if self.hero == "Silent":
            state["player"].update(discards_this_turn=detail["cardsDiscardedThisTurn"],
                                   cards_drawn_this_combat=detail["cardsDrawnThisCombat"])
        state["enemies"] = []
        for enemy in detail["enemies"]:
            if enemy["hp"] <= 0:
                continue
            intents = []
            for it in enemy["intents"]:
                intent = dict(type=it["type"])
                if it["singleDamage"] is not None:
                    intent.update(damage=it["singleDamage"], hits=it["hits"])
                if it["statusCount"] is not None:
                    intent["card_count"] = it["statusCount"]
                intents.append(intent)
            state["enemies"].append(dict(id=enemy["id"], name=enemy["id"], index=len(state["enemies"]), hp=enemy["hp"],
                                         max_hp=enemy["maxHp"], block=enemy["block"], intents=intents,
                                         powers=powers(enemy["powers"]), is_dead=enemy["hp"] <= 0))
        state["decision"] = "combat_play"

    def combat(self, frame, state, layout):
        detail = frame["detail"]
        legal = detail["context"]
        self.combat_board(frame, state, {c["handIndex"] for c in legal if c["kind"] == "PlayCard"})
        cmd, engine = self.h._pick_combat_instinct(self.policy, state, self.config, self.mirror,
                            detail["room"], self.hero, 10, layout, None)
        if cmd is None:
            raise ValueError(f"Unmapped combat decision: {self.policy.unavailable}")
        verb, args = cmd["action"], cmd["args"]
        kind = {"play_card":"PlayCard", "end_turn":"EndTurn", "use_potion":"UsePotion"}[verb]
        potion_index = -1
        if kind == "UsePotion":
            # Instinct's reconstructed belt stores filled, recognized slots compactly.
            known = []
            for potion in state["player"]["potions"]:
                name = self.h.adapter._translate_potion(potion, "public belt")
                if name:
                    known.append((name, potion["slot"]))
            mirrored = self.rs.state_to_dict(self.mirror.state)["player"]["potions"]
            if [name for name,_ in known] != mirrored or not 0 <= args["potion_index"] < len(known):
                raise ValueError("Reconstructed potion identities disagree with the public belt")
            potion_index = known[args["potion_index"]][1]
        live_indices = [i for i,e in enumerate(detail["enemies"]) if e["hp"] > 0]
        target = args.get("target_index", -1)
        if target >= len(live_indices):
            raise ValueError(f"Unmapped living enemy {target}")
        enemy_index = live_indices[target] if target >= 0 else -1
        for candidate in legal:
            if (candidate["kind"] == kind and candidate["handIndex"] == args.get("card_index", -1)
                    and candidate["potionIndex"] == potion_index and candidate["enemyIndex"] == enemy_index):
                self.pending = engine
                return candidate["slot"], "model"
        raise ValueError(f"Engine refused selected combat command {cmd}")

    def combat_selection(self, frame, state, layout):
        detail, obs = frame["detail"], frame["obs"]
        fight = board(frame)
        self.combat_board(frame, fight, set())
        state.update(combat=fight, source_model=detail["context"]["source"])
        if not self.mirror.alive:
            self.policy.fight_started(state)
        run = {**self.h._run_state(state, self.hero), "ascension": 10}
        inferred = []

        def choose(cs, limit):
            picked = self.policy.combat_choice(state, cs, limit, room_type=detail["room"],
                                               bridge_run_state=run, bridge_map=layout)
            if picked is None:
                raise ValueError("Instinct declined the combat selection")
            inferred.append(picked)
            return picked

        def reject_search(*args, **kwargs):
            raise ValueError("Instinct did not resolve the combat selection")

        self.mirror.search_choice_picks = reject_search
        _, picks = self.h.pick_card_select_mirrored(state, self.config, self.mirror, sims=0, instinct_pick=choose)
        if len(inferred) != 1 or inferred[0] != picks:
            raise ValueError("The mirrored selection required a non-model fallback")
        self.pending_picks = picks
        if not picks:
            for label in ("confirm_selection", "cancel_selection"):
                for c in obs["candidates"]:
                    if c["label"] == label:
                        return c["slotIndex"], "model"
            raise ValueError("Engine has no empty-selection option")
        cards = [c for c in obs["candidates"] if c["label"].startswith("CARD.")]
        if len(picks) == 1 and 0 <= picks[0] < len(cards):
            return cards[picks[0]]["slotIndex"], "model"
        raise ValueError(f"Unmapped combat selection {picks}")

    def choose(self, frame):
        screen, detail = frame["screen"], frame["detail"]
        if detail["character"] != self.hero.upper():
            raise ValueError(f"Expected {self.hero}, received {detail['character']}")
        choices = frame["obs"]["candidates"]
        state, layout = board(frame), public_map(frame, self.boss_ids)
        if self.pending:
            self.mirror.advance(self.pending)
            self.pending = None
        if self.pending_picks is not None:
            self.mirror.advance_through_choice(self.pending_picks)
            self.pending_picks = None
        if screen == "Combat":
            return self.combat(frame, state, layout)
        if len(choices) == 1:
            self.policy.saw(state)
            return choices[0]["slotIndex"], "forced"
        if screen == "Event":
            state["decision"] = "event_choice"
            state["event_name"] = detail["eventId"]
            state["options"] = [dict(index=i, title=o["key"], text_key=o["textKey"],
                                     is_locked=not o["enabled"]) for i,o in enumerate(detail["context"])]
            msg = self.h.to_bridge_event(state, self.hero)
        elif screen == "MapPoint":
            state["decision"] = "map_select"
            nodes = []
            for c in choices:
                coord, kind = c["label"].split(":")
                col, row = map(int, coord.split(","))
                nodes.append(dict(col=col, row=row, type=kind))
            state["choices"] = nodes
            msg = self.h.to_bridge_map_select(state, None, self.hero)
        elif screen == "Reward":
            reward_options = detail["context"]
            if any(o["kind"] not in {"TakeCard", "SkipCard"} for o in reward_options):
                raise ValueError("Reward includes a nonstandard alternative")
            offered = [o for o in reward_options if o["kind"] == "TakeCard"]
            skip = next((o for o in reward_options if o["kind"] == "SkipCard"), None)
            state.update(decision="card_reward", cards=[card(o["card"], i) for i, o in enumerate(offered)],
                         can_skip=skip is not None)
            msg = self.h.to_bridge_card_reward(state, self.hero)
        elif screen == "RestSite":
            return self.rest(choices, state, layout, detail)
        elif screen == "Shop":
            return self.shop(choices, state, layout, detail)
        elif screen == "Treasure":
            state["decision"] = "treasure"
            msg = self.h._envelope(state, "treasure", self.hero)
            # The author's solo chest always takes its one relic. Keep the simulator's
            # extra skip visible by default; the opt-in rule is logged separately.
            if self.solo_chest and len(choices) == 2:
                rewards = [c for c in choices if c["label"].startswith("relic:")]
                if len(rewards) == 1 and any(c["label"] == "skip_relic" for c in choices):
                    msg["options"] = [dict(index=0, id=rewards[0]["label"], label=rewards[0]["label"], enabled=True)]
                    ans = self.answer(msg, state, layout)
                    if ans.get("index") != 0:
                        raise ValueError(f"Unexpected solo-chest response {ans}")
                    return rewards[0]["slotIndex"], "author_solo_chest_rule"
            msg["options"] = [dict(index=i, id=c["label"], label=c["label"], enabled=True)
                              for i, c in enumerate(choices)]
        elif screen == "CardSelection":
            ctx, obs = detail["context"], frame["obs"]
            if obs["selectionMaxCount"] > 1:
                raise ValueError("Multi-card selection requires sequential confirmed picks")
            state.update(decision="card_select", source=ctx["nativeSource"], prompt_key=ctx["promptKey"], min_select=obs["selectionMinCount"],
                         max_select=obs["selectionMaxCount"], cards=[card(c,i) for i,c in enumerate(ctx["choices"])],
                         cancelable=any(c["label"] == "cancel_selection" for c in choices))
            if ctx["isLiveCombatSelection"]:
                return self.combat_selection(frame, state, layout)
            msg = self.h.to_bridge_card_select(state, self.hero)
        else:
            raise ValueError(f"Unsupported multiple-choice screen {screen}")
        answer = self.answer(msg, state, layout)
        idx = answer.get("index")
        if screen == "Reward":
            if answer.get("action") == "skip" and skip:
                return skip["slot"], "model"
            if isinstance(idx, int) and 0 <= idx < len(offered):
                return offered[idx]["slot"], "model"
            raise ValueError(f"Unmapped reward decision {answer}")
        if screen == "CardSelection" and answer.get("action") in {"skip","cancel"}:
            return next(c["slotIndex"] for c in choices if c["label"] == "cancel_selection"), "model"
        if idx is None and len(answer.get("indices", [])) == 1:
            idx = answer["indices"][0]
        if not isinstance(idx, int):
            raise ValueError(f"Unsupported {screen} answer {answer}")
        if screen == "Event":
            if not 0 <= idx < len(state["options"]):
                raise ValueError(f"Outside event option list: {answer}")
            label = state["options"][idx]["title"]
            return next(c["slotIndex"] for c in choices if c["label"] == label), "model"
        if not 0 <= idx < len(choices):
            raise ValueError(f"Outside action list: {answer}")
        return choices[idx]["slotIndex"], "model"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","native","weights","dotnet","host","output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--debug-seed", required=True)
    parser.add_argument("--character", choices=("Ironclad","Silent","Defect","Regent","Necrobinder","Fool"),
                        default="Ironclad")
    parser.add_argument("--fool-weights", type=Path)
    parser.add_argument("--panel", type=Path, default=Path("runs/baseline-20261203/seeds.txt"),
                        help="If present, reject seeds in this formal panel")
    parser.add_argument("--solo-chest", action="store_true",
                        help="Use and label the author's take-one-relic rule when the simulator also offers skipping")
    args = parser.parse_args()
    if args.panel.exists() and args.debug_seed in args.panel.read_text(encoding="utf-8-sig").splitlines():
        parser.error("Choose a diagnostic seed outside the formal panel")
    os.environ.update(STS2_GAME_VERSION="v0.114.0", STS2_MIRROR_OBSERVE="1")
    probe = Probe(args)
    counts = Counter()
    complete = False
    host_args = [str(args.dotnet.resolve()), str(args.host.resolve()), args.debug_seed]
    if args.character != "Ironclad":
        host_args.append(args.character)
    with args.output.open("x", encoding="utf-8") as report, subprocess.Popen(
        host_args,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", text=True) as proc:
        try:
            for line in proc.stdout:
                frame = json.loads(line)
                if frame["type"] == "terminal":
                    report.write(json.dumps(frame) + "\n")
                    complete = True
                    break
                try:
                    slot, method = probe.choose(frame)
                except (ValueError, RuntimeError, KeyError, StopIteration) as exc:
                    report.write(json.dumps(dict(type="unsupported", screen=frame["screen"],
                                                seq=frame["seq"], detail=str(exc))) + "\n")
                    break
                selected = next(c for c in frame["obs"]["candidates"] if c["slotIndex"] == slot)
                record = dict(seq=frame["seq"], screen=frame["screen"], candidates=len(frame["obs"]["candidates"]),
                              floor=frame["detail"]["floor"], method=method, slot=slot, label=selected["label"])
                report.write(json.dumps(record) + "\n")
                counts[(method,frame["screen"])] += 1
                proc.stdin.write(json.dumps(dict(seq=frame["seq"], slot=slot)) + "\n")
                proc.stdin.flush()
            else:
                raise RuntimeError(f"Simulator exited before the terminal response (exit {proc.wait()})")
        finally:
            if proc.poll() is None:
                proc.terminate()
    print(dict(counts))
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
