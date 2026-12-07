"""Public A10 offer, native alternative identity, and bilingual explanation contracts."""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from choice_explainer import build_choice_explanations
from spire.schema import ActionCol, CardCol, Kind, OptionCol, Table, Verb
from spirelens_server import SpireLensRuntime, extract_public_state, parse_frame, resolve_analysis_state


class ChoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rt = SpireLensRuntime(ROOT / "vocab", [ROOT / "models/RadarNet_v21_IRONCLAD.pt"])
        cls.eng, cls.vocab = rt.radar, rt.vocab
        with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf-8") as f:
            sample = json.load(f)["CARD_REWARD"]
        raw = base64.b64decode(sample.get("raw_b64") or sample["frame_b64"])
        cls.frame = parse_frame(raw)
        cls.state = resolve_analysis_state(extract_public_state(cls.frame, cls.vocab, None)[0])
        assert cls.state["ascension"] == 10
        reply = rt.handle_request(dict(op="infer", id=1, game="choice", lang="zh",
                                       wishlist=False, attribution=False), raw)
        assert reply["ok"], reply.get("error")
        cls.radar = reply["radar"]
        cls.edits = reply["rationale"]["counterfactuals"]

    def explain(self, frame=None, lang="zh", state=None, radar=None, edits=None):
        return build_choice_explanations(
            self.state if state is None else state, self.radar if radar is None else radar,
            self.edits if edits is None else edits, self.eng, lang, frame=frame or self.frame, vocab=self.vocab)

    def test_real_frame(self):
        rows = self.explain()
        self.assertEqual([r["action_idx"] for r in rows], [0, 1, 2, 3])
        self.assertEqual([r["offer_pos"] for r in rows], [-1, 0, 1, 2])
        skip, wave, cinder, ash = rows
        self.assertEqual(skip["kind"], "skip")
        self.assertIn("11", skip["brief"])
        self.assertEqual(skip["target_id"], "TERROR_EEL_ELITE")
        self.assertEqual(wave["target_id"], "SKULKING_COLONY_ELITE")
        self.assertIn("挡 5", wave["now"])
        self.assertIn("5/11", wave["cost"])
        self.assertIn("5/12", wave["cost"])
        self.assertIn("海螺", wave["cost"])
        self.assertEqual(cinder["target_id"], "PHANTASMAL_GARDENERS_ELITE")
        self.assertIn("随机消耗", cinder["brief"])
        self.assertIn("Bash", cinder["fit"])
        self.assertIn("先消耗", ash["fit"])
        self.assertIn("多打 3", ash["fit"])
        self.assertEqual(self.explain(edits=self.edits[::-1]), rows)
        self.assertTrue(all(r[k] for r in rows for k in ("brief", "now", "future", "fit", "threat", "cost")))
        no_bane = dict(self.state, deck=[r for r in self.state["deck"] if r[0] != "ASCENDERS_BANE"])
        self.assertNotIn("先消耗", self.explain(state=no_bane)[3]["fit"])
        self.assertEqual(self.explain(lang="en")[0]["name"], "Skip")
        self.assertIn("random", self.explain(lang="en")[2]["brief"])
        self.assertEqual(self.explain(), rows)

    def fake_frame(self):
        data = {t: self.frame.table(t).copy() for t in (Table.ACTIONS, Table.CARDS, Table.OPTIONS)}
        class Frame:
            kind = Kind.CARD_REWARD

            def table(self, t):
                return data[t]
        return Frame()

    def test_native_alternatives(self):
        f = self.fake_frame()
        for kind in ("REROLL", "SACRIFICE"):
            f.table(Table.OPTIONS)[0, OptionCol.KEY_ID] = self.vocab.id("card_reward_alt", kind)
            alt = self.explain(f)[0]
            self.assertEqual(alt["kind"], kind.lower())
            self.assertFalse(alt["target_id"])
            self.assertNotEqual(alt["name"], "跳过")
        f.table(Table.ACTIONS)[0, ActionCol.VERB] = Verb.SKIP
        self.assertEqual(self.explain(f)[0]["kind"], "skip")
        f.table(Table.ACTIONS)[0, ActionCol.VERB] = Verb.DISCARD_POTION
        self.assertEqual([r["action_idx"] for r in self.explain(f)], [1, 2, 3])

    def test_duplicate_upgrade_and_enchantment(self):
        f = self.fake_frame()
        cols = f.table(Table.CARDS)
        src = f.table(Table.ACTIONS)[2, ActionCol.SRC_ROW]
        cols[src, CardCol.CARD_ID] = self.vocab.id("card", "ASHEN_STRIKE")
        rows = self.explain(f)
        self.assertEqual(rows[2]["target_id"], rows[3]["target_id"])
        self.assertNotEqual(rows[2]["offer_pos"], rows[3]["offer_pos"])
        cols[src, CardCol.UPGRADE_LEVEL] = 1
        upgraded = self.explain(f)[2]
        self.assertIn("多打 4", upgraded["brief"])
        self.assertFalse(upgraded["target_id"])
        cols[src, CardCol.ENCHANT_ID] = 2
        self.assertIn("附魔", self.explain(f)[2]["brief"])
        cols[src, CardCol.UPGRADE_LEVEL] = 4
        high = self.explain(f)[2]
        self.assertIn("+4", high["name"])
        self.assertIn("缺少", high["brief"])

    def test_no_fabricated_numbers_or_excluded_elite(self):
        self.assertFalse(any(r["target_id"] for r in self.explain(radar=dict(self.radar, character_calibrated=False))))
        state = dict(self.state, last_elite_encounter="PHANTASMAL_GARDENERS_ELITE")
        self.assertNotEqual(self.explain(state=state)[2]["target_id"], state["last_elite_encounter"])
        self.assertTrue(all(not r["target_id"] for r in self.explain(edits=[])[1:]))
        self.assertEqual(build_choice_explanations(self.state, self.radar, [], self.eng, "zh"), [])

    def test_enchantment_id_stays_in_metadata_only(self):
        f = self.fake_frame()
        src = f.table(Table.ACTIONS)[1, ActionCol.SRC_ROW]
        for eid in ("GLAM", "ROYALLY_APPROVED", "SLUMBERING_ESSENCE"):
            f.table(Table.CARDS)[src, CardCol.ENCHANT_ID] = self.vocab.id("enchantment", eid)
            for lang, label in (("zh", "附魔"), ("en", "Enchanted")):
                with self.subTest(eid=eid, lang=lang):
                    row = self.explain(f, lang=lang)[1]
                    self.assertEqual(row["enchantment"], eid)
                    self.assertIn(label, row["brief"])
                    self.assertIn(label, row["now"])
                    for field in ("name", "brief", "now", "fit", "future", "cost", "threat"):
                        self.assertNotIn(eid, row[field])

    def test_role_examples(self):
        for card, expected in (("WHIRLWIND", "X 费"), ("DEADLY_POISON", "中毒"), ("COLD_SNAP", "冰霜"),
                               ("SOLAR_STRIKE", "星星"), ("AFTERLIFE", "召唤"), ("NOCK", "瞄准")):
            with self.subTest(card=card):
                edits = [dict(edit_kind="add_card", action_idx=1, card_id=card)]
                row, = build_choice_explanations(self.state, {}, edits, self.eng, "zh")
                self.assertIn(expected, row["now"])
                self.assertEqual(row["card_id"], card)

    def test_existing_partner_and_mechanical_limits(self):
        for card, partner, word in (("BLADE_DANCE", "PHANTOM_BLADES", "小刀"),
                                    ("BALL_LIGHTNING", "BARRAGE", "空槽"),
                                    ("AFTERLIFE", "UNLEASH", "生命"),
                                    ("SOLAR_STRIKE", "GUIDING_STAR", "星星")):
            with self.subTest(card=card):
                state = dict(self.state, deck=[[partner, 0, "", 1]])
                edits = [dict(edit_kind="add_card", action_idx=1, card_id=card)]
                row, = build_choice_explanations(state, {}, edits, self.eng, "zh")
                self.assertIn(word, row["fit"])
                self.assertIn(self.eng.card_label(partner), row["fit"])
        edits = [dict(edit_kind="add_card", action_idx=1, card_id="BARRICADE")]
        row, = build_choice_explanations(self.state, {}, edits, self.eng, "zh")
        self.assertIn("不能从零", row["fit"])
        self.assertNotIn("还差", row["fit"])
        state = dict(self.state, deck=[["BODY_SLAM", 1, "", 1]])
        row, = build_choice_explanations(state, {}, edits, self.eng, "zh")
        self.assertIn(self.eng.card_label("BODY_SLAM", 1), row["fit"])

    def silent_offer(self, level=0, lang="zh", extra=()):
        f = self.fake_frame()
        cols = f.table(Table.CARDS)
        for idx, cid in enumerate(("HIDDEN_DAGGERS", "CALCULATED_GAMBLE", "PIERCING_WAIL"), 1):
            src = f.table(Table.ACTIONS)[idx, ActionCol.SRC_ROW]
            cols[src, CardCol.CARD_ID] = self.vocab.id("card", cid)
            cols[src, CardCol.UPGRADE_LEVEL] = level
        state = dict(self.state, character="SILENT", total_floor=4, act_name="UNDERDOCKS",
                     deck=[["STRIKE_SILENT", 0, "", 5], ["DEFEND_SILENT", 0, "", 5],
                           ["NEUTRALIZE", 0, "", 1], ["SURVIVOR", 0, "", 1], *extra])
        return self.explain(f, state=state, lang=lang, edits=[])[1:]

    def test_silent_floor_four_choices_and_upgrades(self):
        for level in (0, 1):
            daggers, gamble, wail = self.silent_offer(level)
            self.assertIn("弃 2", daggers["brief"])
            self.assertIn("小刀", daggers["brief"])
            self.assertIn("12" if level else "8", daggers["brief"])
            self.assertEqual("小刀+" in daggers["brief"], bool(level))
            self.assertIn("整手换等量", gamble["brief"])
            self.assertEqual("保留" in gamble["brief"], bool(level))
            self.assertIn("消耗", gamble["future"])
            self.assertIn("不增加手牌数", gamble["cost"])
            self.assertIn(f"全体本回合减 {8 if level else 6} 力量", wail["brief"])
            self.assertIn("多段", wail["brief"])
            self.assertIn(self.eng.card_label("NEUTRALIZE"), wail["fit"])
            self.assertIn("消耗", wail["future"])
            self.assertEqual(len({r["fit"] for r in (daggers, gamble, wail)}), 3)
            for row in (daggers, gamble, wail):
                self.assertNotIn(self.eng.card_label("SURVIVOR"), row["fit"])
                self.assertNotIn("涉及", row["brief"])
                self.assertNotIn("同回合共需", row["fit"])
            daggers, gamble, wail = self.silent_offer(level, "en")
            self.assertIn("Shiv", daggers["brief"])
            self.assertIn("Redraw", gamble["brief"])
            self.assertIn("Exhaust", gamble["future"])
            self.assertIn(f"lose {8 if level else 6} Strength", wail["brief"])
            self.assertIn("this turn", wail["brief"])

    def test_real_synergies_require_owned_known_level(self):
        daggers, gamble, _ = self.silent_offer(extra=[["ACCURACY", 1, "", 1], ["SPEEDSTER", 0, "", 1]])
        self.assertIn(self.eng.card_label("ACCURACY", 1), daggers["fit"])
        self.assertIn("6", daggers["fit"])
        self.assertIn(self.eng.card_label("SPEEDSTER"), gamble["fit"])
        daggers, gamble, _ = self.silent_offer(extra=[["REFLEX", 1, "", 1]])
        for row in (daggers, gamble):
            self.assertIn("抽 3 张", row["fit"])
        for level, enchantment, count in ((1, "MYSTERY", 1), (7, "", 1), (0, "", 0)):
            daggers, gamble, _ = self.silent_offer(extra=[["REFLEX", level, enchantment, count]])
            for row in (daggers, gamble):
                self.assertNotIn(self.eng.card_label("REFLEX"), row["fit"])

    def test_cross_role_specific_interactions(self):
        for card, partner, term in (("INFLAME", "TWIN_STRIKE", "每一段"),
                                    ("GLACIER", "DEFRAGMENT", "集中"),
                                    ("VENERATE", "GUIDING_STAR", "星星"),
                                    ("REANIMATE", "UNLEASH", "生命"),
                                    ("NOCK", "HEAVY_SHOT", "射箭")):
            with self.subTest(card=card):
                state = dict(self.state, deck=[[partner, 0, "", 1]])
                edit = dict(edit_kind="add_card", action_idx=1, card_id=card)
                row, = build_choice_explanations(state, {}, [edit], self.eng, "zh")
                self.assertIn(term, row["fit"])
                self.assertIn(self.eng.card_label(partner), row["fit"])
        values = [("DAGGER_SPRAY", "群伤 4 × 2"), ("TWIN_STRIKE", "打 5 × 2"),
                  ("GLACIER", "两个冰霜球"), ("DODGE_AND_ROLL", "下回合再挡"),
                  ("TRUE_GRIT", "随机消耗"), ("BATTLE_TRANCE", "不能再抽")]
        for card, term in values:
            edit = dict(edit_kind="add_card", action_idx=1, card_id=card)
            row, = build_choice_explanations(self.state, {}, [edit], self.eng, "zh")
            self.assertIn(term, row["now"])

    def catalog_choice(self, card, level, lang):
        edit = dict(edit_kind="add_card", action_idx=1, card_id=card, upgrade=level)
        row, = build_choice_explanations(self.state, {}, [edit], self.eng, lang)
        return row

    def test_tradeoffs_are_visible_in_overview_and_cost(self):
        # Independent v0.114.0 expectations, including costs that are easy to
        # mistake for an unconditional upside when keeping just the first line.
        cases = {
            "THE_GAMBIT": ("未格挡的攻击伤害就会死亡", "unblocked attack damage this combat kills you"),
            "CLASH": ("手牌必须全是攻击牌", "all-Attack hand"),
            "ENCORE": ("本回合只能再出 1 张牌", "only 1 more card this turn"),
            "BORROWED_TIME": ("本回合每张牌额外耗 1 费", "cards cost 1 extra energy this turn"),
            "PANIC_BUTTON": ("2 回合不能从牌获得格挡", "no Block from cards for 2 turns"),
            "BRIGHTEST_FLAME": ("失去 2 点生命上限", "lose 2 max HP"),
            "BULK_UP": ("失去 1 个充能球槽", "lose 1 orb slot"),
            "HYPERBEAM": ("本回合失去 3 集中", "lose 3 Focus this turn"),
            "FRIENDSHIP": ("失去", "Strength"),
            "SHARED_FATE": ("自己失去 2 力量", "lose 2 Strength yourself"),
            "BONE_SHARDS": ("奥斯提随后死亡", "Osty then dies"),
            "FIEND_FIRE": ("消耗全部剩余手牌", "exhaust your remaining hand"),
            "SECOND_WIND": ("消耗手中全部非攻击牌", "exhaust all non-Attacks in hand"),
            "FLAK_CANNON": ("消耗所有状态牌", "exhaust all your Status cards"),
            "VOID_FORM": ("立即结束你的回合", "end your turn immediately"),
            "CRIMSON_MANTLE": ("回合开始时失去 1 生命", "lose 1 HP at the start of your turn"),
            "INFERNO": ("回合开始时失去 1 生命", "lose 1 HP at the start of your turn"),
            "FIGHT_THROUGH": ("弃牌堆加入 2 张伤口", "2 Wounds to discard"),
            "BOOST_AWAY": ("弃牌堆加入 1 张晕眩", "a Dazed to discard"),
            "GUNK_UP": ("弃牌堆加入 1 张黏液", "a Slimed to discard"),
            "MIGHTY_SHIELD": ("抽牌堆加入 3 张晕眩", "3 Dazed to draw"),
            "MIGHTY_WEAPON": ("抽牌堆加入 2 张晕眩", "2 Dazed to draw"),
            "TURBO": ("弃牌堆加入 1 张虚空", "a Void to discard"),
        }
        for cid, pair in cases.items():
            for level in (0, 1):
                for lang, warning in zip(("zh", "en"), pair):
                    with self.subTest(cid=cid, level=level, lang=lang):
                        row = self.catalog_choice(cid, level, lang)
                        for field in ("brief", "now", "cost"):
                            self.assertIn(warning, row[field])
                        if cid == "THE_GAMBIT":
                            self.assertIn(str((50, 75)[level]), row["brief"])
                        if cid == "TURBO":
                            self.assertEqual(row["brief"].count("获得" if lang == "zh" else "gain"), 1)

    def test_trigger_and_upgrade_differences(self):
        cases = {
            "FEED": ("致命时生命上限加", "on Fatal"),
            "THE_HUNT": ("致命时额外获得", "on Fatal"),
            "SHOW_OFF": ("非爪牙敌人死亡", "non-minion enemy dies"),
            "SUNDER": ("此牌击杀时", "if this kills"),
            "ESCAPE_PLAN": ("若抽到技能牌", "if you draw a Skill"),
            "EVIL_EYE": ("若已消耗过牌", "if you exhausted a card"),
            "CHO_FIRM": ("若有箭", "if you have an Arrow"),
            "DEATHS_DOOR": ("若施加过灾厄", "if you applied Doom"),
            "DISMANTLE": ("目标易伤时", "if the target is Vulnerable"),
            "SPITE": ("本回合若失去过生命", "if you lost HP this turn"),
            "FTL": ("本回合已出牌少于", "if you played fewer than"),
            "HEAVY_SHOT": ("瞄准加成生效", "Aim applies"),
            "COMPILE_DRIVER": ("每种不同的充能球", "per distinct orb type"),
            "DELAY": ("下回合获得", "next turn"),
            "BOMBARDMENT": ("回合开始时若在消耗堆", "from the exhaust pile at turn start"),
            "HOWL_FROM_BEYOND": ("回合结束时若在消耗堆", "from the exhaust pile at turn end"),
            "FLAME_BARRIER": ("本回合每次受攻击", "per attack this turn"),
            "SETUP_STRIKE": ("本回合获得", "Strength this turn"),
            "FOCUSED_STRIKE": ("本回合获得", "Focus this turn"),
            "STRANGLE": ("本回合此后每出一张牌", "each further play this turn"),
        }
        for cid, pair in cases.items():
            for level in (0, 1):
                for lang, trigger in zip(("zh", "en"), pair):
                    with self.subTest(cid=cid, level=level, lang=lang):
                        row = self.catalog_choice(cid, level, lang)
                        self.assertIn(trigger, row["brief"])
                        self.assertIn(trigger, row["now"])
        for cid, base, upgraded in (
                ("KI_CHANT", "顶 3 张", "顶 4 张"), ("STOKE", "随机牌", "随机升级牌"),
                ("PRIMAL_FORCE", "巨石", "巨石+"), ("DEMON_FORM", "3 力量", "4 力量"),
                ("WRAITH_FORM", "2 无实体", "3 无实体"), ("FEED", "上限加 3", "上限加 4"),
                ("CRUSH_UNDER", "失去 1 力量", "失去 2 力量"), ("DYING_STAR", "失去 9 力量", "失去 11 力量"),
                ("REAVE", "灵魂", "灵魂+"), ("ARMAMENTS", "一张手牌", "所有手牌")):
            with self.subTest(cid=cid):
                self.assertIn(base, self.catalog_choice(cid, 0, "zh")["brief"])
                self.assertIn(upgraded, self.catalog_choice(cid, 1, "zh")["brief"])
                self.assertNotIn(upgraded, self.catalog_choice(cid, 0, "zh")["brief"])

    def test_all_catalog_levels(self):
        edits = [dict(action_idx=i, card_id=cid, upgrade=lv["level"], edit_kind="add_card")
                 for i, (cid, lv) in enumerate((name, lv) for name, levels in
                                               self.eng.builder.card_levels_by_name.items() for lv in levels)]
        for lang in ("zh", "en"):
            rows = build_choice_explanations(self.state, {}, edits, self.eng, lang)
            self.assertEqual(len(rows), len(edits))
            self.assertNotIn("None", json.dumps(rows, allow_nan=False))
            self.assertFalse(any("同回合共需" in row["fit"] or "printed energy in one turn" in row["fit"] for row in rows))


if __name__ == "__main__":
    unittest.main()
