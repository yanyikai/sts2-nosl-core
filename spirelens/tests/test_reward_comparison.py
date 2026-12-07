"""Policy/action alignment and player-visible v0.114.0 reward comparisons."""
import copy
import json
from pathlib import Path
import sys
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "server"))
from choice_explainer import build_choice_explanations
from reward_comparison import build_reward_comparison


class Catalog:
    def __init__(self):
        self.builder = self
        v = json.loads((BASE / "vocab" / "vocab.json").read_bytes())
        catalogue = json.loads((BASE / "vocab" / "catalog.json").read_bytes())
        assert v["game_version"] == catalogue["game_version"] == "v0.114.0"
        self.entries = v["categories"]
        self.data = catalogue["categories"]
        self.card_levels_by_name = {self.entries["card"]["entries"][int(k)]: levels
                                    for k, levels in self.data["card"].items()}

    def card_label(self, cid, upg=0, lang="zh"):
        zh = {"ACCURACY": "精准", "HIDDEN_DAGGERS": "隐秘匕首", "BLADE_DANCE": "刀刃之舞",
              "PIERCING_WAIL": "尖啸", "CALCULATED_GAMBLE": "计算下注", "NEUTRALIZE": "中和"}
        label = cid.replace("_", " ").title()
        if lang == "zh":
            label = zh.get(cid, label)
        return label + ("+" if upg else "")


def entry(name, level=0, count=1, enchantment=""):
    return (name, level, enchantment, count)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = Catalog()

    def setUp(self):
        self.state = dict(character="SILENT", act_index=0, max_energy=3, ascension=10, hp=61,
                          relics=[], potions=[], deck=[entry("BLADE_DANCE"), entry("NEUTRALIZE")])
        self.policy = dict(mounted=True, top_action_idx=7, candidates=[
            dict(action_idx=7, rank=1), dict(action_idx=3, rank=2), dict(action_idx=5, rank=3),
            dict(action_idx=0, rank=4)])

    def choices(self, lang="zh", upgrade=0, ench="", ids=("CALCULATED_GAMBLE", "ACCURACY", "PIERCING_WAIL")):
        cfs = [dict(action_idx=idx, card_id=cid, upgrade=upgrade if cid == "ACCURACY" else 0,
                    enchantment=ench if cid == "ACCURACY" else "", edit_kind="add_card")
               for idx, cid in zip((3, 5, 7), ids)]
        rows = build_choice_explanations(self.state, {}, cfs, self.eng, lang)
        rows.append(dict(action_idx=0, kind="skip", card_id="", upgrade=0, enchantment="", offer_pos=-1,
                         name="Skip" if lang == "en" else "跳过", brief="Keep this deck." if lang == "en" else "维持当前牌组。"))
        return rows

    def compare(self, lang="zh", *, focus=None, choices=None, **opts):
        rows = self.choices(lang, **opts) if choices is None else choices
        return build_reward_comparison(self.state, rows, self.eng, lang, self.policy, focus_action=focus)

    def test_explicit_action_and_default_counterintuitive_pick(self):
        rows = self.choices()
        original = copy.deepcopy((self.state, self.policy, rows))
        pair = self.compare(choices=rows[::-1])
        self.assertEqual(set(pair), {"preferred_action", "focus_action", "question", "answer", "evidence"})
        self.assertEqual((pair["preferred_action"], pair["focus_action"]), (7, 5))
        self.assertIn("精准", pair["question"])
        self.assertIn("尖啸", pair["question"])
        self.assertIn("减 6 力量", pair["answer"])
        self.assertIn("1 费", pair["answer"])
        self.assertIn("每把小刀加 4", pair["answer"])
        self.assertIn("先用掉", pair["answer"])
        self.assertIn("产 3 把", pair["evidence"])
        self.assertIn("基础多 12", pair["evidence"])
        self.assertNotIn("毒", json.dumps(pair, ensure_ascii=False))
        self.assertEqual(self.compare(focus=3)["focus_action"], 3)
        self.assertEqual(self.compare(focus=0)["focus_action"], 0)
        self.assertEqual((self.state, self.policy, rows), original)

    def test_poison_is_compared_to_the_setup_not_treated_as_a_motive(self):
        for cid, phrase in (("DEADLY_POISON", "单独抽到"), ("BOUNCING_FLASK", "分散"),
                            ("POISONED_STAB", "单独抽到"), ("HAZE", "虚弱"),
                            ("SNAKEBITE", "等结算"), ("OUTBREAK", "立刻结算")):
            rows = self.choices(ids=("NEUTRALIZE", "ACCURACY", cid))
            pair = self.compare(choices=rows)
            self.assertIn(phrase, pair["answer"])
            self.assertNotIn("请看牌面", rows[2]["brief"])
            self.assertNotIn("未找到", rows[1]["fit"])
            self.assertNotIn("偏爱", pair["answer"])
            self.assertIn("12", pair["evidence"])

    def test_compare_discard_pressure_and_energy(self):
        pair = self.compare(ids=("DAGGER_THROW", "ANTICIPATE", "HIDDEN_DAGGERS"))
        self.assertIn("先抽再弃", pair["answer"])
        side = self.compare(ids=("DAGGER_THROW", "ANTICIPATE", "HIDDEN_DAGGERS"), focus=5)
        self.assertIn("同回合", side["answer"])

    def test_every_fixed_generator_and_level(self):
        for cid, counts in {"BLADE_DANCE": (3, 4), "CLOAK_AND_DAGGER": (1, 2),
                            "BLADE_OF_INK": (2, 3), "HIDDEN_DAGGERS": (2, 2),
                            "LEADING_STRIKE": (2, 2), "FAN_OF_KNIVES": (4, 5),
                            "UP_MY_SLEEVE": (3, 4)}.items():
            for level, count in enumerate(counts):
                with self.subTest(cid=cid, level=level):
                    self.state["deck"] = [entry(cid, level, 2)]
                    row = self.compare(upgrade=level)
                    self.assertIn("2 张已确认", row["evidence"])
                    self.assertIn(f"每次产 {count} 把", row["evidence"])
                    self.assertIn(f"基础多 {count * (4 + 2 * level)} 伤", row["evidence"])
                    self.assertNotIn(f"基础多 {2 * count * (4 + 2 * level)} 伤", row["evidence"])
                    if cid == "HIDDEN_DAGGERS":
                        self.assertIn("弃 2 张", row["evidence"])
                    if cid == "FAN_OF_KNIVES":
                        self.assertIn("每个目标", row["evidence"])

    def test_real_conditions_are_not_counted_as_fixed(self):
        for cid, clue in (("INFINITE_BLADES", "回合开始"), ("STORM_OF_STEEL", "每弃一张"), ("THE_MOON", "空余手牌位")):
            self.state["deck"] = [entry(cid, 1)]
            row = self.compare(upgrade=1)
            self.assertIn(clue, row["evidence"])
            self.assertIn("若" if cid != "INFINITE_BLADES" else "打出才", row["evidence"])
        self.state["deck"] = [entry("UP_MY_SLEEVE")]
        self.state["max_energy"] = 2
        self.assertIn("超过基础 2 费", self.compare()["evidence"])

    def test_skip_potion_or_scroll_and_missing_sources(self):
        self.policy["top_action_idx"] = 0
        self.state["deck"] = [entry(cid) for cid in ("PHANTOM_BLADES", "KNIFE_TRAP", "AFTERIMAGE", "BLADE_SYMPHONY")]
        self.state["deck"] += [entry("HIDDEN_DAGGERS", enchantment="GLAM"), entry("BLADE_DANCE", 9)]
        row = self.compare()
        self.assertIn("未确认产刀牌", row["evidence"])
        self.assertIn("2 张附魔或未知牌", row["evidence"])
        self.assertIn("跳过", row["answer"])
        for category, name, field in (("relic", "NINJA_SCROLL", "Shivs"), ("potion", "CUNNING_POTION", "Cards")):
            idx = self.eng.entries[category]["entries"].index(name)
            self.assertEqual(self.eng.data[category][str(idx)]["vars"][field]["base"], 3)
        self.state.update(relics=[["NINJA_SCROLL", 0]], potions=["CUNNING_POTION"])
        evidence = self.compare()["evidence"]
        self.assertIn("卷轴开局给 3 把", evidence)
        self.assertIn("药水一次给 3 把", evidence)
        self.assertNotIn("24 伤", evidence)
        self.assertNotIn("GLAM", json.dumps(row, ensure_ascii=False))

    def test_unknown_accuracy_does_not_get_a_number(self):
        for opts in (dict(ench="GLAM"), dict(upgrade=7)):
            row = self.compare(**opts)
            self.assertIn("未核实", row["evidence"])
            self.assertNotIn("基础多", row["evidence"])
            self.assertNotIn("GLAM", str(row))

    def test_english_accuracy_top_and_banned_rows(self):
        self.policy["top_action_idx"] = 5
        self.policy["candidates"][0]["banned"] = True
        row = self.compare("en", upgrade=1)
        self.assertEqual((row["preferred_action"], row["focus_action"]), (5, 3))
        self.assertIn("Accuracy+", row["question"])
        self.assertIn("6 per Shiv", row["answer"])
        self.assertIn("+18 base damage", row["evidence"])
        self.assertIn("Calculated Gamble", row["answer"])
        self.assertNotRegex(str(row), r"[\u3400-\u9fff]")
        self.assertIsNone(self.compare(focus=7))

    def test_non_shiv_context_and_duplicate_choices(self):
        ids = ("COLD_SNAP", "IRON_WAVE", "INFLAME")
        self.state["deck"] = [entry("BARRAGE")]
        row = self.compare(ids=ids)
        self.assertEqual(row["focus_action"], 3)
        self.assertIn("Barrage", row["evidence"])
        self.assertIn("空槽", row["evidence"])
        self.state["deck"] = [entry("STRIKE_IRONCLAD", count=5)]
        self.assertIn("5 张可确认的攻击牌", self.compare(ids=ids)["evidence"])
        row = self.compare(ids=("COLD_SNAP", "IRON_WAVE", "COLD_SNAP"))
        self.assertIn("没有证据", row["evidence"])

    def test_absence_malformed_and_same_row_do_not_fabricate_a_preference(self):
        for policy in (None, {}, {"mounted": False, "top_action_idx": 7}, {"ok": False, "top_action_idx": 7},
                       {"top_action_idx": 2}, {"top_action_idx": -1}, {"top_action_idx": True}):
            self.assertIsNone(build_reward_comparison(self.state, self.choices(), self.eng, "zh", policy))
        for focus in (7, 99, -1, True):
            self.assertIsNone(self.compare(focus=focus))
        rows = self.choices()
        self.assertIsNone(self.compare(choices=rows + rows[:1]))
        self.assertIsNone(self.compare(choices=[rows[2]]))


if __name__ == "__main__":
    unittest.main()
